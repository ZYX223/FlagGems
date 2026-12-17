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

from copy import deepcopy

import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.matmul_precision import round_tf32_rne


@triton.jit
def _canonicalize_prerounded_tf32(value):
    # Keep NaNs distinct from infinities when clearing the low mantissa bits.
    bits = value.to(tl.uint32, bitcast=True)
    special = (bits & 0x7F800000) == 0x7F800000
    tail = (bits & 0x1FFF) != 0
    bits = tl.where(special & tail, bits | 0x2000, bits)
    return (bits & 0xFFFFE000).to(tl.float32, bitcast=True)


@triton.jit
def _round_dense_kernel(
    x,
    y,
    n,
    CANONICAL: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    PITCH: tl.constexpr,
):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    src = pos
    if WIDTH:
        src = (pos // WIDTH).to(tl.int64) * PITCH + pos % WIDTH
    value = round_tf32_rne(tl.load(x + src, mask=pos < n, other=0.0))
    if CANONICAL:
        value = _canonicalize_prerounded_tf32(value)
    tl.store(y + pos, value, mask=pos < n)


@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_kernel(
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
    INPUT_PRECISION: tl.constexpr,
    PRE_ROUNDED: tl.constexpr,
    TILED: tl.constexpr,
    GROUPED: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    BETA_IS_ZERO: tl.constexpr,
    BIAS_IS_VECTOR: tl.constexpr,
    BIAS_IS_SCALAR: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SHORT_K: tl.constexpr,
):
    if GROUP_SIZE_M > 1:
        pid = ext.program_id(0)
        grid_m = tl.cdiv(M, BLOCK_SIZE_M)
        if not GROUPED:
            pid += ext.program_id(1) * grid_m
        grid_n = tl.cdiv(N, BLOCK_SIZE_N)
        width = GROUP_SIZE_M * grid_n
        first = pid // width * GROUP_SIZE_M
        size = tl.minimum(grid_m - first, GROUP_SIZE_M)
        pid_m = first + pid % width % size
        pid_n = pid % width // size
    elif TILED:
        # Adjacent column tiles reuse the same activation rows.
        pid_m = ext.program_id(1)
        pid_n = ext.program_id(0)
    else:
        pid_m = ext.program_id(0)
        pid_n = ext.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    # Tiled N has no tail. Redirect only padded rows and mask their stores.
    rows = tl.minimum(offs_m, M - 1) if TILED else offs_m
    a_ptrs = a_ptr + rows[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    accumulator = tl.zeros(
        (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float64 if IS_FP64 else tl.float32
    )
    steps = 1 if SHORT_K else tl.cdiv(K, BLOCK_SIZE_K)
    for k in range(0, steps):
        if TILED:
            # All canonical tiles use a 32-wide K with no reduction tail.
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            a = (a.to(tl.uint32, bitcast=True) & 0xFFFFE000).to(
                tl.float32, bitcast=True
            )
            b = (b.to(tl.uint32, bitcast=True) & 0xFFFFE000).to(
                tl.float32, bitcast=True
            )
        else:
            valid_k = offs_k < K - k * BLOCK_SIZE_K
            a = tl.load(
                a_ptrs, mask=(offs_m < M)[:, None] & valid_k[None, :], other=0.0
            )
            b = tl.load(
                b_ptrs, mask=valid_k[:, None] & (offs_n < N)[None, :], other=0.0
            )
        if INPUT_PRECISION == "fp16":
            a = a.to(tl.float16)
            b = b.to(tl.float16)
        elif IS_FP64:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        elif INPUT_PRECISION == "tf32" and not PRE_ROUNDED:
            a = round_tf32_rne(a)
            b = round_tf32_rne(b)
        if INPUT_PRECISION == "tf32":
            accumulator += tl.dot(a, b, input_precision="tf32")
        else:
            accumulator += tl.dot(a, b, input_precision="ieee")
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    if BETA_IS_ZERO:
        result = accumulator * alpha
    else:
        if BIAS_IS_VECTOR:
            bias = tl.load(
                i_ptr + offs_n * stride_in,
                mask=offs_n < N,
                other=0.0,
            )[None, :]
        elif BIAS_IS_SCALAR:
            bias = tl.load(i_ptr)
        else:
            i_ptrs = i_ptr + offs_m[:, None] * stride_im + offs_n[None, :] * stride_in
            bias = tl.load(i_ptrs, mask=mask, other=0.0)
        if TILED:
            # The pre-rounded path requires alpha == beta == 1.
            result = accumulator + bias
        else:
            result = accumulator * alpha + bias.to(accumulator.dtype) * beta
    if FUSE_SILU:
        value = result.to(c_ptr.dtype.element_ty).to(tl.float32)
        result = value / (1.0 + tl.exp(-value))
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, result.to(c_ptr.dtype.element_ty), mask=mask)


def _addmm_tuner(name, group_size=1):
    # LibTuner shares a benchmark table across tuners for the same JIT function.
    # Add the scheduling field locally so generic AddMM keeps its original schema.
    configs = deepcopy(runtime.get_tuned_config(name))
    for config in configs:
        config.kwargs.setdefault("GROUP_SIZE_M", group_size)
    return libentry()(
        libtuner(
            configs=configs,
            key=[
                "M",
                "N",
                "K",
                "stride_am",
                "stride_ak",
                "stride_bk",
                "stride_bn",
                "stride_im",
                "stride_in",
                "stride_cm",
                "stride_cn",
                "INPUT_PRECISION",
                "TILED",
                "GROUPED",
                "PRE_ROUNDED",
                "FUSE_SILU",
                "BETA_IS_ZERO",
            ],
            warmup=5,
            rep=10,
        )(addmm_kernel)
    )


dense_addmm = _addmm_tuner("addmm")
tiled_addmm = _addmm_tuner("addmm_tiled")
grouped_addmm = _addmm_tuner("addmm_grouped", group_size=8)
short_k_addmm = _addmm_tuner("addmm_short_k")
