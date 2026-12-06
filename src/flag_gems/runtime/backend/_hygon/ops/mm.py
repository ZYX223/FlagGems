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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.matmul_precision import float32_dot_precision, matmul_dot, round_tf32_rne

logger = logging.getLogger(__name__)



@triton.jit
def _canonicalize_prerounded_tf32(value):
    bits = value.to(tl.uint32, bitcast=True)
    special = bits & 2139095040 == 2139095040
    tail = bits & 8191 != 0
    canonical = tl.where(special & tail, bits | 8192, bits) & 4294959104
    return canonical.to(tl.float32, bitcast=True)

@triton.jit
def _mask_canonical_tf32(value):
    bits = value.to(tl.uint32, bitcast=True) & 4294959104
    return bits.to(tl.float32, bitcast=True)

@triton.jit
def _mm_dot(a, b, pre_rounded: tl.constexpr, input_precision: tl.constexpr, out_dtype: tl.constexpr):
    if pre_rounded:
        a = _mask_canonical_tf32(a)
        b = _mask_canonical_tf32(b)
        return tl.dot(a, b, input_precision=input_precision, out_dtype=out_dtype)
    else:
        return matmul_dot(a, b, input_precision=input_precision, out_dtype=out_dtype)

@triton.jit
def round_dense_kernel(x, y, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    xval = tl.load(x + offsets, mask=offsets < n, other=0.0)
    tl.store(y + offsets, _canonicalize_prerounded_tf32(round_tf32_rne(xval)), mask=offsets < n)

@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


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

    # --------------------------
    # match naming: num_pid_m, num_pid_n
    # --------------------------
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # reorder for L2
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    group_size_m = min(num_pid_m - group_id * GROUP_M, GROUP_M)

    pid_m = group_id * GROUP_M + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # --------------------------
    # match naming: offs_am, offs_bn, offs_k
    # --------------------------
    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # contiguous aligned offsets (ram/rbn → offs_am/offs_bn)
    offs_am_cont = tl.max_contiguous(tl.multiple_of(offs_am % M, BLOCK_M), BLOCK_M)
    offs_bn_cont = tl.max_contiguous(tl.multiple_of(offs_bn % N, BLOCK_N), BLOCK_N)

    # previous K multiple
    # prev_k_mult = prev_multiple_of(K, BLOCK_K)
    prev_k_mult = tl.cdiv(K, BLOCK_K) * BLOCK_K - BLOCK_K

    # accumulator
    if IS_FP64:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # --------------------------
    # main K loop
    # --------------------------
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

        if IS_FP64:
            accumulator += _mm_dot(
                a, b, pre_rounded=PRE_ROUNDED, out_dtype=tl.float64, input_precision=FLOAT32_PRECISION
            )
        else:
            accumulator += _mm_dot(
                a, b, pre_rounded=PRE_ROUNDED, out_dtype=tl.float32, input_precision=FLOAT32_PRECISION
            )

    # --------------------------
    # loop peel
    # --------------------------
    rk = prev_k_mult + offs_k
    mask_k = rk < K

    if EVEN_K:
        a = tl.load(
            a_ptr + (offs_am_cont[:, None] * stride_am + rk[None, :] * stride_ak)
        )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + offs_bn_cont[None, :] * stride_bn)
        )
    elif IS_FP64:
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
    else:
        a = tl.load(
            a_ptr + (offs_am_cont[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_k[None, :],
        )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + offs_bn_cont[None, :] * stride_bn),
            mask=mask_k[:, None],
        )

    if a.dtype != b.dtype:
        a = a.to(c_ptr.dtype.element_ty)
        b = b.to(c_ptr.dtype.element_ty)

    if IS_FP64:
        accumulator += _mm_dot(
            a, b, pre_rounded=PRE_ROUNDED, out_dtype=tl.float64, input_precision=FLOAT32_PRECISION
        )
    else:
        accumulator += _mm_dot(
            a, b, pre_rounded=PRE_ROUNDED, out_dtype=tl.float32, input_precision=FLOAT32_PRECISION
        )

    # cast to output dtype
    accumulator = accumulator.to(c_ptr.dtype.element_ty)

    # --------------------------
    # rematerialize offsets for store
    # (match naming: offs_cm, offs_cn)
    # --------------------------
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


def mm(a, b):
    logger.debug("GEMS_HYGON MM")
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
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=32,
            GROUP_M=8,
            num_stages=1,
            num_warps=4,
            num_ldmatrixes=0,
            IS_FP64=a.dtype == torch.float64,
            FLOAT32_PRECISION=float32_dot_precision(a.dtype, b.dtype, a.device.type),
        )
    return c


def mm_out(a, b, *, out):
    logger.debug("GEMS_HYGON MM_OUT")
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
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=32,
            GROUP_M=8,
            num_stages=1,
            num_warps=4,
            num_ldmatrixes=0,
            IS_FP64=a.dtype == torch.float64,
            FLOAT32_PRECISION=float32_dot_precision(a.dtype, b.dtype, a.device.type),
        )
    return c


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
        acc += _mm_dot(a, b, pre_rounded=PRE_ROUNDED, out_dtype=tl.float32, input_precision=FLOAT32_PRECISION)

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



# Isolated long-K FP32 candidate: keep original public behavior outside this scope.
_SPLITK_STAGE2_PARTITIONS = 16
_SPLITK_STAGE2_WORKSPACE_BYTES = 64 * 1024 * 1024
_splitk_stage2_original_mm = mm


def _splitk_stage2_eligible(a, b):
    if a.ndim != 2 or b.ndim != 2:
        return False
    M, K = a.shape
    if K != b.shape[0] or a.device != b.device:
        return False
    N = b.shape[1]
    return (
        a.dtype == torch.float32 and b.dtype == torch.float32
        and M > 0 and N > 0 and K >= 4096
        and a.stride(0) == 1 and a.stride(1) >= M
        and b.stride(1) == 1 and b.stride(0) >= N
        and _SPLITK_STAGE2_PARTITIONS * M * N * 4 <= _SPLITK_STAGE2_WORKSPACE_BYTES
        and float32_dot_precision(a.dtype, b.dtype, a.device.type) == "tf32"
    )


def _splitk_stage2_mm(a, b):
    M, K = a.shape
    N = b.shape[1]
    output = torch.empty((M, N), device=a.device, dtype=torch.float32)
    partials = torch.empty((_SPLITK_STAGE2_PARTITIONS, M, N), device=a.device, dtype=torch.float32)
    with torch_device_fn.device(a.device):
        _splitk_stage2_partial[(triton.cdiv(M, 64) * triton.cdiv(N, 64), _SPLITK_STAGE2_PARTITIONS)](
            a, b, partials, M, N, K, *a.stride(), *b.stride(),
            SPLIT_K=_SPLITK_STAGE2_PARTITIONS, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
            FLOAT32_PRECISION="tf32", num_warps=4, num_stages=1, num_ldmatrixes=0,
        )
        _splitk_stage2_reduce[(triton.cdiv(M * N, 256),)](
            partials, output, M, N, *output.stride(),
            SPLIT_K=_SPLITK_STAGE2_PARTITIONS, BLOCK_SIZE=256, num_warps=4, num_stages=1,
        )
    return output


def mm(a, b):
    if _splitk_stage2_eligible(a, b):
        return _splitk_stage2_mm(a, b)
    return _splitk_stage2_original_mm(a, b)


# Isolated qualification fix: never launch a peeled matrix kernel for K=0.
# Only valid, same-device FP32 empty dimensions are handled here. Every
# nonempty input and unsupported API combination retains the original path.
_rne_empty_original_mm = mm
_rne_empty_original_mm_out = mm_out


def _rne_empty_matrix_result(a, b, out=None):
    if not (a.ndim == b.ndim == 2 and a.shape[1] == b.shape[0]
            and a.device == b.device and a.dtype == b.dtype == torch.float32):
        return None
    M, K = a.shape
    N = b.shape[1]
    if M != 0 and K != 0 and N != 0:
        return None
    if out is not None:
        if not (out.shape == (M, N) and out.dtype == a.dtype and out.device == a.device):
            return None
        return out.zero_() if K == 0 else out
    return a.new_zeros((M, N)) if K == 0 else a.new_empty((M, N))


def mm(a, b):
    empty = _rne_empty_matrix_result(a, b)
    return _rne_empty_original_mm(a, b) if empty is None else empty


def mm_out(a, b, *, out):
    empty = _rne_empty_matrix_result(a, b, out)
    return _rne_empty_original_mm_out(a, b, out=out) if empty is None else empty


def _preround_eligible(a,b,precision,budget=4*1024**3):
 if precision!='tf32' or a.ndim!=2 or b.ndim!=2:return False
 m,k=a.shape;n=b.shape[1]
 if k!=b.shape[0] or min(m,k,n)<=0 or a.device!=b.device:return False
 if any(str(x.dtype)!='torch.float32' or x.is_conj() or x.is_neg() for x in (a,b)):return False
 if str(a.device).split(':')[0]!='cuda':return False
 for x in (a,b):
  if not ((x.stride(1)==1 and x.stride(0)==x.shape[1]) or (x.stride(0)==1 and x.stride(1)==x.shape[0])):return False
 return min(m,n,k)>=128 and n%128==0 and m*n>=256*(m+n) and m*n*k>=2**30 and 4*(a.numel()+b.numel())<=budget


# A bounded per-call optimization for large dense products. Smaller, strided,
# non-TF32 and out= calls keep the established implementation. No input cache.
_preround_parent_mm = mm

def _preround_dense(x):
    y = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)
    round_dense_kernel[(triton.cdiv(x.numel(), 4096),)](
        x, y, x.numel(), BLOCK=4096, num_warps=4
    )
    return y

def mm(a, b):
    precision = float32_dot_precision(a.dtype, b.dtype, a.device.type)
    if not _preround_eligible(a, b, precision):
        return _preround_parent_mm(a, b)
    split = _splitk_stage2_eligible(a, b)
    M, K = a.shape
    N = b.shape[1]
    with torch_device_fn.device(a.device):
        a, b = _preround_dense(a), _preround_dense(b)
        out = torch.empty((M, N), dtype=torch.float32, device=a.device)
        if split:
            partials = torch.empty((16, M, N), dtype=torch.float32, device=a.device)
            _splitk_stage2_partial[(triton.cdiv(M, 128)*triton.cdiv(N, 128), 16)](
                a, b, partials, M, N, K, *a.stride(), *b.stride(),
                SPLIT_K=16, BLOCK_M=128, BLOCK_N=128, BLOCK_K=32,
                PRE_ROUNDED=True, FLOAT32_PRECISION="tf32",
                num_warps=4, num_stages=1, num_ldmatrixes=0,
            )
            _splitk_stage2_reduce[(triton.cdiv(M*N, 256),)](
                partials, out, M, N, *out.stride(), SPLIT_K=16,
                BLOCK_SIZE=256, num_warps=4, num_stages=1,
            )
        else:
            grid = (triton.cdiv(M,128)*triton.cdiv(N,128),)
            mm_kernel[grid](
                a, b, out, M, N, K, *a.stride(), *b.stride(), *out.stride(),
                BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP_M=8,
                IS_FP64=False, PRE_ROUNDED=True, FLOAT32_PRECISION="tf32",
                EVEN_K=K % 32 == 0,
                FULL_TILE_STORE=K % 32 == 0,
                num_warps=4, num_stages=1, num_ldmatrixes=0,
            )
    return out

