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
from functools import cached_property

from flag_gems.utils import libentry, libtuner
from flag_gems.utils.libentry import LibTuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.matmul_precision import float32_dot_precision, matmul_dot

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
    key=["M", "N", "K", "stride_am", "stride_bk"],
    strategy=["align32", "align32", "align32", "align32", "align32"],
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
            acc += matmul_dot(a, b, out_dtype=tl.float32, input_precision=FLOAT32_PRECISION)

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
        acc += matmul_dot(a, b, out_dtype=tl.float32, input_precision=FLOAT32_PRECISION)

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


# Project candidate: same arithmetic, separate FP32 TF32 pipeline configuration.
_pipeline_stage2_kernel = libentry()(libtuner(
    configs=[triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2)],
    key=["M", "N", "K", "stride_am", "stride_bk"],
    strategy=["align32", "align32", "align32", "align32", "align32"],
    warmup=5, rep=5,
)(mm_kernel.jit_function))


def _pipeline_stage2_eligible(a, b, out, precision):
    # Keep narrow/underfilled output grids on the original tuner.
    # The isolated candidate requires at least 64 64x64 output tiles;
    # this conservative measured-region hypothesis is qualified separately.
    return (a.dtype == b.dtype == out.dtype == torch.float32
            and precision == "tf32"
            and a.shape[0] > 0 and a.shape[1] > 0 and b.shape[1] >= 64
            and ((a.shape[0] + 63) // 64) * ((b.shape[1] + 63) // 64) >= 64)


class _LongKFixedTileTuner(LibTuner.get("default")):
    # Fixed candidates must not be altered by process-wide auto block sizing.
    @cached_property
    def cache_key(self):
        # Config and benchmark rows from auto-adjusting tuners are not reusable.
        return super().cache_key + "_fixed_longk_tiles_v1"

    def _bench(self, *args, config, **meta):
        from triton import knobs as _knobs
        from triton.runtime.errors import OutOfResources, PTXASError
        from triton.compiler.errors import CompileTimeAssertionFailure
        verbose = _knobs.autotuning.print
        if verbose:
            print(f'Autotuning kernel {self.base_fn.__name__} with config {config}')
        conflicts = meta.keys() & config.kwargs.keys()
        if conflicts:
            raise ValueError(f"Conflicting meta-parameters: {', '.join(conflicts)}. Make sure that you don't re-define auto-tuned symbols.")
        current = dict(meta, **config.all_kwargs())
        meta_key = tuple(sorted(current.items()))
        if meta_key in self.seen_tuned_metas:
            return self.seen_tuned_metas[meta_key]
        full_nargs = {**self.nargs, **current}

        def kernel_call():
            if config.pre_hook:
                config.pre_hook(full_nargs)
            self.pre_hook(full_nargs)
            try:
                self.fn.run(*args, **current)
            except Exception as e:
                try:
                    self.post_hook(full_nargs, exception=e)
                finally:
                    raise
            self.post_hook(full_nargs, exception=None)
        try:
            rett = self.do_bench(kernel_call, quantiles=(0.5, 0.2, 0.8))
        except (OutOfResources, CompileTimeAssertionFailure, PTXASError) as e:
            if verbose:
                print(f'Autotuning failed with {e}')
            rett = [float('inf'), float('inf'), float('inf')]
        self.seen_tuned_metas[meta_key] = rett
        return rett


# Reuse the existing FP32/RNE dot kernel with a bounded reduction span.
# The outer accumulation is FP32; one scratch output is reused for all spans.
_longk_segment_kernel = libentry()(libtuner(
    configs=[
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": block_n, "BLOCK_K": 64},
            num_warps=4, num_stages=2, num_ctas=1,
        )
        for block_n in (64, 32)
    ],
    key=[
        "M", "N", "K", "stride_am", "stride_ak", "stride_bk", "stride_bn",
        "stride_cm", "stride_cn", "FLOAT32_PRECISION",
    ],
    strategy="default", policy=_LongKFixedTileTuner, warmup=5, rep=5,
)(mm_kernel.jit_function))


def _longk_stream_eligible(a, b, out, precision):
    return (
        a.ndim == b.ndim == out.ndim == 2
        and a.shape[1] == b.shape[0]
        and a.shape[0] > 0 and b.shape[1] > 1 and a.shape[1] > 4096
        and out.shape == (a.shape[0], b.shape[1])
        and a.dtype == b.dtype == out.dtype == torch.float32
        and a.device == b.device == out.device and precision == "tf32"
        and not any(t.is_neg() or t.is_conj() for t in (a, b, out))
        and torch._debug_has_internal_overlap(out) == 0
        and not torch._C._overlaps(out, a)
        and not torch._C._overlaps(out, b)
    )


def _longk_stream_mm(a, b, out):
    M, K = a.shape
    N = b.shape[1]
    scratch = torch.empty((M, N), device=a.device, dtype=torch.float32)
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        out.zero_()
        for begin in range(0, K, 4096):
            end = min(begin + 4096, K)
            av, bv = a[:, begin:end], b[begin:end, :]
            _longk_segment_kernel[grid](
                av, bv, scratch, M, N, end - begin,
                av.stride(0), av.stride(1), bv.stride(0), bv.stride(1),
                scratch.stride(0), scratch.stride(1),
                dtype="float32", GROUP_M=8, IS_FP64=False,
                FLOAT32_PRECISION="tf32",
            )
            out.add_(scratch)
    return out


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
    precision = float32_dot_precision(a.dtype, b.dtype, a.device.type)
    if _longk_stream_eligible(a, b, c, precision):
        return _longk_stream_mm(a, b, c)
    kernel = _pipeline_stage2_kernel if _pipeline_stage2_eligible(a, b, c, precision) else mm_kernel
    with torch_device_fn.device(a.device):
        kernel[grid](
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
            FLOAT32_PRECISION=precision,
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
    precision = float32_dot_precision(a.dtype, b.dtype, a.device.type)
    if _longk_stream_eligible(a, b, c, precision):
        return _longk_stream_mm(a, b, c)
    kernel = _pipeline_stage2_kernel if _pipeline_stage2_eligible(a, b, c, precision) else mm_kernel
    with torch_device_fn.device(a.device):
        kernel[grid](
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
            FLOAT32_PRECISION=precision,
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
    a_dtype = a.dtype
    b_dtype = b.dtype
    M, K = a.shape
    _, N = b.shape
    if N == 1:
        c_dtype = get_higher_dtype(a_dtype, b_dtype)
        c = torch.empty((M, N), device=a.device, dtype=c_dtype)
        return gemv_mm(a, b, c, M, K)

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
