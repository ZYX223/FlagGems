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
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

from ._matrix import (
    _ENABLED,
    _GRAPH_ROWS,
    _tf32_trunc,
    dot_precision,
    native_mm,
    s5000_tf32,
)

logger = logging.getLogger(__name__)

EXPAND_CONFIG_FILENAME = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "mm_mthreads_expand.yaml")
)

# Module-level capability flag: evaluated once at import time, then reused as
# a constant for the entire process lifetime with no repeated parsing overhead.
# False when Triton < 3.2 (e.g. 3.1), True when Triton >= 3.2.
SQMMA_ON = tuple(int(x) for x in triton.__version__.split(".")[:2]) >= (3, 2)


def is_supported_sqmma_layout(tensor):
    return tensor.is_contiguous() or (
        tensor.stride(0) == 1 and tensor.stride(1) == tensor.shape[0]
    )


def is_sqmma_compatible(a, b, N, K):
    return (
        SQMMA_ON
        and a.dim() == 2
        and b.dim() == 2
        and a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and is_supported_sqmma_layout(a)
        and is_supported_sqmma_layout(b)
        and N % 8 == 0
        and K % 8 == 0
    )


@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm"),
    key=["M", "N", "K", "stride_am", "stride_bk", "FLOAT32_PRECISION"],
    strategy=["align32", "align32", "align32", "align32", "align32", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mm",
    flagtune_expand_op_name="mm",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.jit
def mm_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_FP64: tl.constexpr = False,
    FLOAT32_PRECISION: tl.constexpr = "ieee",
):
    # matrix multiplication
    pid = ext.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)
    # do matrix multiplication
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M).to(tl.int64)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N).to(tl.int64)
    rm = rm.to(tl.int64)
    rn = rn.to(tl.int64)
    prev_multiple = prev_multiple_of(K, BLOCK_K)

    if IS_FP64:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, prev_multiple, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int64)
        a = tl.load(A + (ram[:, None] * stride_am + rk[None, :] * stride_ak))
        b = tl.load(B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn))
        if a.dtype != b.dtype:
            a = a.to(C.dtype.element_ty)
            b = b.to(C.dtype.element_ty)
        if IS_FP64:
            acc += tl.dot(a, b, input_precision=FLOAT32_PRECISION)
        else:
            acc += tl.dot(a, b, out_dtype=tl.float32, input_precision=FLOAT32_PRECISION)

    # loop peeling
    rk = (prev_multiple + tl.arange(0, BLOCK_K)).to(tl.int64)
    mask_k = rk < K
    a = tl.load(
        A + (ram[:, None] * stride_am + rk[None, :] * stride_ak), mask=mask_k[None, :]
    )
    b = tl.load(
        B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn), mask=mask_k[:, None]
    )
    if a.dtype != b.dtype:
        a = a.to(C.dtype.element_ty)
        b = b.to(C.dtype.element_ty)
    if IS_FP64:
        acc += tl.dot(a, b, input_precision=FLOAT32_PRECISION)
    else:
        acc += tl.dot(a, b, out_dtype=tl.float32, input_precision=FLOAT32_PRECISION)

    acc = acc.to(C.dtype.element_ty)
    # rematerialize rm and rn to save registers
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    # handles write-back with reduction-splitting
    tl.store(C, acc, mask=mask)


@libentry()
@libtuner(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 64}),
    ],
    key=["M", "K", "stride_am", "stride_bk"],
    strategy=["align32", "align32", "align32", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mm",
    flagtune_expand_op_name="gemv",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.jit
def gemv_kernel(
    A,
    B,
    C,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = ext.program_id(0)

    row_start = pid * BLOCK_M
    row_offset = row_start + tl.arange(0, BLOCK_M)
    row_mask = row_offset < M

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        k_offset = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offset < K

        a_ptrs = A + row_offset[:, None] * stride_am + k_offset[None, :] * stride_ak
        a = tl.load(a_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)

        b_ptrs = B + k_offset * stride_bk
        b = tl.load(b_ptrs, mask=k_mask, other=0.0)

        # Keep the reduction in fp32 so N=1 GEMV matches the mm path more closely.
        a = a.to(tl.float32)
        b = b.to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)

    c_ptrs = C + row_offset * stride_cm
    acc = acc.to(C.dtype.element_ty)
    tl.store(c_ptrs, acc, mask=row_mask)


_ordered_datatypes = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def get_higher_dtype(a, b):
    if a is b:
        return a

    assert a in _ordered_datatypes
    assert b in _ordered_datatypes

    for d in _ordered_datatypes:
        if a is d:
            return b
        if b is d:
            return a


@libentry()
@triton.jit
def _four_feature_mm_part(
    A, B, Partial, M: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    split = tl.program_id(1)
    k = split * BK + tl.arange(0, BK)
    a = _tf32_trunc(
        tl.load(
            A + k[:, None] * M + rows[None, :],
            (k[:, None] < K) & (rows[None, :] < M),
            other=0.0,
        )
    )
    for channel in tl.static_range(4):
        b = _tf32_trunc(tl.load(B + k * 4 + channel, k < K, other=0.0))
        sums = tl.sum(a * b[:, None], axis=0)
        tl.store(Partial + split * M * 4 + rows * 4 + channel, sums, rows < M)


@libentry()
@triton.jit
def _four_feature_mm_finish(
    Partial,
    Out,
    E: tl.constexpr,
    PARTS: tl.constexpr,
    BP: tl.constexpr,
    BE: tl.constexpr,
):
    elements = tl.program_id(0) * BE + tl.arange(0, BE)
    splits = tl.arange(0, BP)
    values = tl.load(
        Partial + splits[:, None] * E + elements[None, :],
        (splits[:, None] < PARTS) & (elements[None, :] < E),
        other=0.0,
    )
    tl.store(Out + elements, tl.sum(values, axis=0), elements < E)


def _four_feature_mm_impl(a, b):
    if (
        not _ENABLED
        or a.ndim != 2
        or a.shape[0] != 512
        or a.shape[1] not in _GRAPH_ROWS
    ):
        return None
    m, k = a.shape
    if b.shape != (k, 4) or a.stride() != (1, m) or b.stride() != (4, 1):
        return None
    if not s5000_tf32(a, b):
        return None
    with torch_device_fn.device(a.device):
        parts = triton.cdiv(k, 128)
        partial = torch.empty((parts, m, 4), device=a.device, dtype=a.dtype)
        out = torch.empty((m, 4), device=a.device, dtype=a.dtype)
        _four_feature_mm_part[(triton.cdiv(m, 32), parts)](
            a, b, partial, m, k, 32, 128, num_warps=4
        )
        _four_feature_mm_finish[(triton.cdiv(m * 4, 16),)](
            partial, out, m * 4, parts, triton.next_power_of_2(parts), 16, num_warps=8
        )
    return out


_MM_SPLIT_K_BLOCK = 64
_MM_SPLIT_K_PARTS = 16
_MM_SPLIT_K_WORKSPACE_CAP = 48 * 1024 * 1024


@triton.jit
def _mm_split_k_kernel(
    A,
    B,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_AM: tl.constexpr,
    STRIDE_AK: tl.constexpr,
    STRIDE_BK: tl.constexpr,
    STRIDE_BN: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP_M: tl.constexpr,
    TILES_PER_SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    grid_m: tl.constexpr = M // BLOCK
    grid_n: tl.constexpr = N // BLOCK
    width: tl.constexpr = GROUP_M * grid_n
    group_first_m = pid // width * GROUP_M
    group_size_m = tl.minimum(grid_m - group_first_m, GROUP_M)
    pid_m = group_first_m + pid % group_size_m
    pid_n = (pid % width) // group_size_m
    rm = (pid_m * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    rn = (pid_n * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    input_k = tl.arange(0, BLOCK).to(tl.int64)
    first_k = split * TILES_PER_SPLIT * BLOCK
    stop_k = tl.minimum(first_k + TILES_PER_SPLIT * BLOCK, K)
    last_k = tl.cdiv(stop_k, BLOCK) * BLOCK - BLOCK
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for start_k in range(first_k, last_k, BLOCK):
        rk = start_k + input_k
        a = tl.load(A + rm[:, None] * STRIDE_AM + rk[None, :] * STRIDE_AK)
        b = tl.load(B + rk[:, None] * STRIDE_BK + rn[None, :] * STRIDE_BN)
        acc += tl.dot(a, b, out_dtype=tl.float32, input_precision="tf32")
    rk = last_k + input_k
    a = tl.load(
        A + rm[:, None] * STRIDE_AM + rk[None, :] * STRIDE_AK,
        mask=rk[None, :] < stop_k,
        other=0.0,
    )
    b = tl.load(
        B + rk[:, None] * STRIDE_BK + rn[None, :] * STRIDE_BN,
        mask=rk[:, None] < stop_k,
        other=0.0,
    )
    acc += tl.dot(a, b, out_dtype=tl.float32, input_precision="tf32")
    tl.store(P + split.to(tl.int64) * M * N + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _mm_split_k_reduce_kernel(
    P, C, OUTPUT_ELEMENTS: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < OUTPUT_ELEMENTS
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for split in tl.static_range(SPLITS):
        acc += tl.load(P + split * OUTPUT_ELEMENTS + offsets, mask=mask, other=0.0)
    tl.store(C + offsets, acc, mask=mask)


def _can_use_mm_split_k(a, b, M, N, K):
    block = _MM_SPLIT_K_BLOCK
    if not (131072 <= K <= 327680 and 512 <= N <= 1536 and 64 <= M <= 512):
        return False
    if M % block or N % block:
        return False
    tiles = (M // block) * (N // block)
    if (
        not 64 <= tiles <= 192
        or _MM_SPLIT_K_PARTS * M * N * 4 > _MM_SPLIT_K_WORKSPACE_CAP
    ):
        return False
    if (
        b.shape[0] != K
        or a.layout != torch.strided
        or b.layout != torch.strided
        or a.stride() != (1, M)
        or b.stride() != (N, 1)
        or a.storage_offset() != 0
        or b.storage_offset() != 0
    ):
        return False
    return s5000_tf32(a, b)


def _mm_split_k(a, b, M, N, K):
    block = _MM_SPLIT_K_BLOCK
    splits = _MM_SPLIT_K_PARTS
    tiles = (M // block) * (N // block)
    tiles_per_split = triton.cdiv(triton.cdiv(K, block), splits)
    logger.debug("GEMS_MTHREADS MM_SPLIT_K_16")
    with torch_device_fn.device(a.device):
        partial = torch.empty((splits, M, N), device=a.device, dtype=torch.float32)
        c = torch.empty((M, N), device=a.device, dtype=torch.float32)
        _mm_split_k_kernel[(tiles, splits)](
            a,
            b,
            partial,
            M,
            N,
            K,
            *a.stride(),
            *b.stride(),
            block,
            8,
            tiles_per_split,
            num_warps=4,
            num_stages=2,
        )
        _mm_split_k_reduce_kernel[(triton.cdiv(M * N, 256),)](
            partial,
            c,
            M * N,
            splits,
            256,
            num_warps=4,
            num_stages=1,
        )
    return c


def mm_fma(a, b):
    logger.debug("GEMS_MTHREADS MM_FMA")
    device = a.device
    # handle non-contiguous inputs if necessary
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    # checks constraints
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    # allocates output
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    c = torch.empty((M, N), device=device, dtype=c_dtype)
    # launch kernel
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        mm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            dtype=str(a.dtype).split(".")[-1],
            GROUP_M=8,
            IS_FP64=a.dtype == torch.float64,
            FLOAT32_PRECISION=dot_precision(a, b),
        )
    return c


def gemv_mm(a, b, c, M, K):
    logger.debug(
        "GEMS_MTHREADS MM_GEMV_, [shape info]: [%s, %s, 1](M, K, N)",
        M,
        K,
    )
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]),)
    with torch_device_fn.device(a.device):
        gemv_kernel[grid](
            a,
            b,
            c,
            M,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            c.stride(0),
        )
    return c


def mm_out(a, b, *, out):
    logger.debug("GEMS_MTHREADS MM_OUT")
    # handle non-contiguous inputs if necessary
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    # checks constraints
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    # allocates output
    c = out
    if N == 1:
        return gemv_mm(a, b, c, M, K)
    # launch kernel
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        mm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            dtype=str(a.dtype).split(".")[-1],
            GROUP_M=8,
            IS_FP64=a.dtype == torch.float64,
            FLOAT32_PRECISION=dot_precision(a, b),
        )
    return c


def sqmma_descriptor_pre_hook(nargs):
    nargs["a_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
    nargs["b_desc"].block_shape = [nargs["BLOCK_K"], nargs["BLOCK_N"]]
    nargs["c_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_N"]]


@libentry()
@libtuner(
    configs=[
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
            num_stages=1,
            num_warps=4,
            pre_hook=sqmma_descriptor_pre_hook,
        )
    ],
    key=["M", "N", "K", "dtype"],
    strategy=["align32", "align32", "align32", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mm",
    flagtune_expand_op_name="mm_sqmma",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
    flagtune_pre_hook=sqmma_descriptor_pre_hook,
)
@triton.jit
def mm_sqmma_kernel(
    a_desc,
    b_desc,
    c_desc,
    M,
    N,
    K,
    dtype: tl.constexpr,
    GROUP_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = ext.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)
    offs_am = (pid_m * BLOCK_M).to(tl.int32)
    offs_bn = (pid_n * BLOCK_N).to(tl.int32)
    offs_k = 0
    offs_k = offs_k.to(tl.int32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load_tensor_descriptor(a_desc, [offs_am, offs_k])
        b = tl.load_tensor_descriptor(b_desc, [offs_k, offs_bn])
        accumulator = tl.dot(a, b, acc=accumulator)
        offs_k += BLOCK_K
    tl.store_tensor_descriptor(c_desc, [offs_am, offs_bn], accumulator.to(c_desc.dtype))


def mm_sqmma(A, B, M, N, K):
    logger.debug("GEMS_MTHREADS MM_SQMMA")
    device = A.device
    if not A.is_contiguous():
        A = A.contiguous()
    if not B.is_contiguous():
        B = B.contiguous()
    a_type = A.dtype
    b_type = B.dtype
    assert a_type == b_type, "Mat A and Mat B should have the same dtype"
    c_dtype = get_higher_dtype(a_type, b_type)
    C = torch.empty((M, N), dtype=c_dtype, device=device)
    desc_a = TensorDescriptor.from_tensor(A, [1, 1])
    desc_b = TensorDescriptor.from_tensor(B, [1, 1])
    desc_c = TensorDescriptor.from_tensor(C, [1, 1])
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        1,
        1,
    )
    mm_sqmma_kernel[grid](
        desc_a,
        desc_b,
        desc_c,
        M,
        N,
        K,
        str(a_type).split(".")[-1],
    )
    return C


def mm(a, b):
    native = native_mm(a, b)
    if native is not None:
        return native
    narrowed = _four_feature_mm_impl(a, b)
    if narrowed is not None:
        return narrowed
    a_dtype = a.dtype
    b_dtype = b.dtype
    M, K = a.shape
    _, N = b.shape
    if N == 1:
        c_dtype = get_higher_dtype(a_dtype, b_dtype)
        c = torch.empty((M, N), device=a.device, dtype=c_dtype)
        return gemv_mm(a, b, c, M, K)

    if _can_use_mm_split_k(a, b, M, N, K):
        return _mm_split_k(a, b, M, N, K)

    if is_sqmma_compatible(a, b, N, K):
        return mm_sqmma(
            a,
            b,
            M,
            N,
            K,
        )
    else:
        return mm_fma(a, b)
