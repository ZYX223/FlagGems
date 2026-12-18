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
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.matmul_precision import float32_dot_precision, matmul_dot

from .addmm.addmm import _preround, _supports_tf32

logger = logging.getLogger(__name__)

_SPLIT_K = 16
_SPLIT_WORKSPACE_BYTES = 64 * 1024**2
_PREROUND_BYTES = 4 * 1024**3


@triton.jit
def _mask_canonical_tf32(value):
    bits = value.to(tl.uint32, bitcast=True) & 0xFFFFE000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _mm_dot(
    a,
    b,
    pre_rounded: tl.constexpr,
    input_precision: tl.constexpr,
    out_dtype: tl.constexpr,
):
    if pre_rounded:
        a = _mask_canonical_tf32(a)
        b = _mask_canonical_tf32(b)
        return tl.dot(a, b, input_precision=input_precision, out_dtype=out_dtype)
    else:
        return matmul_dot(a, b, input_precision=input_precision, out_dtype=out_dtype)


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def mm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_FP64: tl.constexpr = False,
    FLOAT32_PRECISION: tl.constexpr = "ieee",
    PRE_ROUNDED: tl.constexpr = False,
    EVEN_K: tl.constexpr = False,
    FULL_TILE_STORE: tl.constexpr = False,
):
    pid = ext.program_id(0)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # reorder for L2
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    group_size_m = min(num_pid_m - group_id * GROUP_M, GROUP_M)

    pid_m = group_id * GROUP_M + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    offs_am_cont = tl.max_contiguous(tl.multiple_of(offs_am % M, BLOCK_M), BLOCK_M)
    offs_bn_cont = tl.max_contiguous(tl.multiple_of(offs_bn % N, BLOCK_N), BLOCK_N)

    prev_k_mult = tl.cdiv(K, BLOCK_K) * BLOCK_K - BLOCK_K

    acc_dtype: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_dtype)

    for start_k in range(0, prev_k_mult, BLOCK_K):
        rk = start_k + offs_k

        a = tl.load(
            a_ptr + (offs_am_cont[:, None] * stride_am + rk[None, :] * stride_ak)
        )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + offs_bn_cont[None, :] * stride_bn)
        )

        if a.dtype != b.dtype:
            a = a.to(c_ptr.dtype.element_ty)
            b = b.to(c_ptr.dtype.element_ty)

        accumulator += _mm_dot(a, b, PRE_ROUNDED, FLOAT32_PRECISION, acc_dtype)

    rk = prev_k_mult + offs_k
    mask_k = rk < K

    if EVEN_K:
        a = tl.load(
            a_ptr + (offs_am_cont[:, None] * stride_am + rk[None, :] * stride_ak)
        )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + offs_bn_cont[None, :] * stride_bn)
        )
    else:
        a = tl.load(
            a_ptr + (offs_am_cont[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + offs_bn_cont[None, :] * stride_bn),
            mask=mask_k[:, None],
            other=0.0,
        )

    if a.dtype != b.dtype:
        a = a.to(c_ptr.dtype.element_ty)
        b = b.to(c_ptr.dtype.element_ty)

    accumulator += _mm_dot(a, b, PRE_ROUNDED, FLOAT32_PRECISION, acc_dtype)

    accumulator = accumulator.to(c_ptr.dtype.element_ty)

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    c_ptr = c_ptr + (offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn)
    mask_store = (offs_cm < M)[:, None] & (offs_cn < N)[None, :]

    if FULL_TILE_STORE:
        if ((pid_m + 1) * BLOCK_M <= M) & ((pid_n + 1) * BLOCK_N <= N):
            tl.store(c_ptr, accumulator)
        else:
            tl.store(c_ptr, accumulator, mask=mask_store)
    else:
        tl.store(c_ptr, accumulator, mask=mask_store)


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


@triton.jit
def _splitk_stage2_partial(
    A,
    B,
    P,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FLOAT32_PRECISION: tl.constexpr = "ieee",
    PRE_ROUNDED: tl.constexpr = False,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)

    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    total_k_iters = tl.cdiv(K, BLOCK_K)
    k_per_split = tl.cdiv(total_k_iters, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = min((pid_k + 1) * k_per_split, total_k_iters)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_start, k_end):
        offsets_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(
            A + offsets_m[:, None] * stride_am + offsets_k[None, :] * stride_ak,
            mask=(offsets_m[:, None] < M) & (offsets_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            B + offsets_k[:, None] * stride_bk + offsets_n[None, :] * stride_bn,
            mask=(offsets_k[:, None] < K) & (offsets_n[None, :] < N),
            other=0.0,
        )
        acc += _mm_dot(
            a,
            b,
            pre_rounded=PRE_ROUNDED,
            out_dtype=tl.float32,
            input_precision=FLOAT32_PRECISION,
        )

    p_ptrs = P + pid_k * M * N + offsets_m[:, None] * N + offsets_n[None, :]
    mask = (offsets_m < M)[:, None] & (offsets_n < N)[None, :]
    tl.store(p_ptrs, acc, mask=mask)


@triton.jit
def _splitk_stage2_reduce(
    P,
    C,
    M,
    N,
    stride_cm,
    stride_cn,
    SPLIT_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < M * N
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for split_id in range(0, SPLIT_K):
        acc += tl.load(P + split_id * M * N + offsets, mask=mask, other=0.0)

    offsets_m = offsets // N
    offsets_n = offsets % N
    c_ptrs = C + offsets_m * stride_cm + offsets_n * stride_cn
    tl.store(c_ptrs, acc, mask=mask)


def _preround_eligible(a, b, precision):
    if precision != "tf32":
        return False
    m, k = a.shape
    n = b.shape[1]
    # Round once per input only when reuse across output tiles pays for the copies.
    return (
        min(m, n, k) >= 128
        and n % 128 == 0
        and m * n >= 256 * (m + n)
        and m * n * k >= 2**30
        and (a.numel() + b.numel()) * a.element_size() <= _PREROUND_BYTES
        and all(
            not x.is_conj()
            and not x.is_neg()
            and (x.is_contiguous() or x.t().is_contiguous())
            for x in (a, b)
        )
    )


def _preround_dense(x):
    return _preround(x, canonical=True)


def _use_split_k(a, b):
    m, k = a.shape
    n = b.shape[1]
    return (
        k >= 4096
        and a.stride(0) == 1
        and a.stride(1) >= m
        and b.stride(1) == 1
        and b.stride(0) >= n
        and _SPLIT_K * m * n * a.element_size() <= _SPLIT_WORKSPACE_BYTES
    )


def _launch_mm(a, b, precision, *, pre_rounded=False, out=None):
    m, k = a.shape
    n = b.shape[1]
    split = out is None and precision == "tf32" and _use_split_k(a, b)
    if out is None:
        out = a.new_empty((m, n), dtype=get_higher_dtype(a.dtype, b.dtype))
    if m == 0 or n == 0 or k == 0:
        return out.zero_() if k == 0 else out

    block = 128 if pre_rounded else 64
    tiles = triton.cdiv(m, block) * triton.cdiv(n, block)
    with torch_device_fn.device(a.device):
        if not pre_rounded and not split:
            if a.stride(0) > 1 and a.stride(1) > 1:
                a = a.contiguous()
            if b.stride(0) > 1 and b.stride(1) > 1:
                b = b.contiguous()

        if split:
            # Reduce consecutive K ranges in a fixed order, without atomics.
            partials = a.new_empty((_SPLIT_K, m, n))
            _splitk_stage2_partial[(tiles, _SPLIT_K)](
                a,
                b,
                partials,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                SPLIT_K=_SPLIT_K,
                BLOCK_M=block,
                BLOCK_N=block,
                BLOCK_K=32,
                FLOAT32_PRECISION=precision,
                PRE_ROUNDED=pre_rounded,
                num_warps=4,
                num_stages=1,
                num_ldmatrixes=0,
            )
            _splitk_stage2_reduce[(triton.cdiv(m * n, 256),)](
                partials,
                out,
                m,
                n,
                *out.stride(),
                SPLIT_K=_SPLIT_K,
                BLOCK_SIZE=256,
                num_warps=4,
                num_stages=1,
            )
        else:
            even_k = pre_rounded and k % 32 == 0
            mm_kernel[(tiles,)](
                a,
                b,
                out,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                *out.stride(),
                BLOCK_M=block,
                BLOCK_N=block,
                BLOCK_K=32,
                GROUP_M=8,
                IS_FP64=a.dtype == torch.float64,
                FLOAT32_PRECISION=precision,
                PRE_ROUNDED=pre_rounded,
                EVEN_K=even_k,
                FULL_TILE_STORE=even_k,
                num_warps=4,
                num_stages=1,
                num_ldmatrixes=0,
            )
    return out


def _precision(a, b):
    precision = float32_dot_precision(a.dtype, b.dtype, a.device.type)
    if precision == "tf32" and not _supports_tf32(driver.active.get_current_target()):
        return "ieee"
    return precision


def _preround_parent_mm(a, b):
    return _launch_mm(a, b, _precision(a, b))


def mm(a, b):
    logger.debug("GEMS_HYGON MM")
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    precision = _precision(a, b)
    if _preround_eligible(a, b, precision):
        with torch_device_fn.device(a.device):
            return _launch_mm(
                _preround_dense(a), _preround_dense(b), precision, pre_rounded=True
            )
    return _preround_parent_mm(a, b)


def mm_out(a, b, *, out):
    logger.debug("GEMS_HYGON MM_OUT")
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    return _launch_mm(a, b, _precision(a, b), out=out)
