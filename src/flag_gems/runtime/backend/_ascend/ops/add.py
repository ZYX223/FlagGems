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

import torch
import triton
import triton.language as tl

from flag_gems.ops.add import add as _generic_add
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from ._pointwise import equal_contiguous, run_pointwise

logger = logging.getLogger(__name__)

# Ascend requires coreDim <= 65535 (docs/content/en/optimization/ascend.md).
# The persistent kernel loops over tiles, so every input size fits a single
# capped launch; uncapped grids would fail above n = 65535 * 8192.
_ADD_MAX_GRID = 65535


@lru_cache(maxsize=None)
def _add_vector_cores(device_index):
    properties = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return properties["num_vectorcore"]


# ---------------------------------------------------------------- handwritten
# Ascend fast path. The pointwise_dynamic generator adds per-element reindex
# and a fixed 512-element tile; on 910B that makes add ~2x slower than aclnn
# (graph double-loop 11-03: fg 4.66us vs native 2.27us). This handwritten
# kernel follows the proven mul.py persistent pattern: contiguous offsets,
# numel-scaled BLOCK, grid capped at the coreDim limit.
@libentry()
@triton.jit
def _add_hw_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)


def _add_hw_block(n, cores):
    # Larger tiles maximise streaming bandwidth; 8192 keeps a 4-byte dtype
    # inside the bishengir UB limit. Inputs too small to fill one big tile
    # per core shrink BLOCK instead so the work spreads across all vector
    # cores (greater_equal_.py scales the same way; the fixed 4096/8192
    # tiers left <=16 programs busy and regressed bf16 (1024, 1) to 0.88x).
    big_block = 8192
    if n <= big_block * cores:
        per = (n + cores - 1) // cores
        per_pow2 = 1 << max(0, (per - 1)).bit_length()
        return min(big_block, max(256, per_pow2))
    return big_block


def _try_hw_add(A, B, alpha):
    if not isinstance(alpha, (int, float)):
        # complex or 0-dim-tensor alpha must fall back instead of raising
        # from float() or forcing a D2H sync (_kunlunxin/ops/add.py guards
        # the same way).
        return None
    if float(alpha) != 1.0:
        # The kernel adds directly. alpha != 1 must keep aten's fp32-opmath
        # single rounding; a multiply-based kernel flipped 1 ULP on a
        # fraction of fp16/bf16 elements (alpha=-0.999/100.001/-111.999),
        # so those calls take the generic path instead.
        return None
    if A.dtype != B.dtype or A.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return None
    if A.shape != B.shape or not (A.is_contiguous() and B.is_contiguous()):
        return None
    out = torch.empty_like(A)
    n = A.numel()
    if n == 0:
        return out
    cores = _add_vector_cores(A.device.index)
    block = _add_hw_block(n, cores)
    grid = min(triton.cdiv(n, block), _ADD_MAX_GRID)
    with torch_device_fn.device(A.device):
        _add_hw_kernel[(grid,)](
            A, B, out, n, BLOCK_SIZE=block, num_warps=4, num_stages=3
        )
    return out


def _collapsed_row_stride(shape, strides):
    """Return a constant physical row stride for a suffix-contiguous view."""

    if len(shape) < 2 or len(shape) != len(strides) or strides[-1] != 1:
        return None
    row_stride = strides[-2]
    if row_stride <= 0:
        return None
    expected = row_stride
    for dim in range(len(shape) - 2, -1, -1):
        if shape[dim] != 1 and strides[dim] != expected:
            return None
        expected *= shape[dim]
    return row_stride


def _select_rows_per_program(suffix, n_rows):
    if suffix == 1:
        if n_rows < 256:
            return 8
        if n_rows < 8_192:
            return 32
        if n_rows <= 65_536:
            return 512
        return 8
    if suffix <= 16:
        if n_rows < 256:
            return 64
        if n_rows <= 65_536:
            return 32
        return 256
    return 2


@libentry()
@triton.jit(do_not_specialize=["alpha"])
def _suffix_add_kernel(
    A,
    B,
    out,
    alpha,
    n_rows,
    suffix,
    stride_a_row,
    stride_a_suffix,
    stride_b_row,
    stride_b_suffix,
    stride_out_row,
    stride_out_suffix,
    ROWS_PER_PROGRAM: tl.constexpr,
    BLOCK_SUFFIX: tl.constexpr,
):
    pid = ext.program_id(0)
    rows = pid * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    columns = tl.arange(0, BLOCK_SUFFIX)
    mask = (rows < n_rows)[:, None] & (columns < suffix)[None, :]
    a_offsets = rows[:, None] * stride_a_row + columns[None, :] * stride_a_suffix
    b_offsets = rows[:, None] * stride_b_row + columns[None, :] * stride_b_suffix
    out_offsets = rows[:, None] * stride_out_row + columns[None, :] * stride_out_suffix
    a = tl.load(A + a_offsets, mask=mask, other=0.0)
    b = tl.load(B + b_offsets, mask=mask, other=0.0)
    tl.store(out + out_offsets, a + b * alpha, mask=mask)


def _launch_suffix_add(A, B, alpha):
    out = torch.empty(A.shape, device=A.device, dtype=A.dtype)
    suffix = A.shape[-1]
    n_rows = A.numel() // suffix
    if n_rows == 0:
        return out
    rows_per_program = max(
        _select_rows_per_program(suffix, n_rows),
        triton.next_power_of_2(triton.cdiv(n_rows, _ADD_MAX_GRID)),
    )
    block_suffix = triton.next_power_of_2(suffix)
    stride_a_row = _collapsed_row_stride(A.shape, A.stride())
    stride_b_row = _collapsed_row_stride(B.shape, B.stride())
    grid = (triton.cdiv(n_rows, rows_per_program),)
    with torch_device_fn.device(A.device):
        _suffix_add_kernel[grid](
            A,
            B,
            out,
            alpha,
            n_rows,
            suffix,
            stride_a_row,
            A.stride(-1),
            stride_b_row,
            B.stride(-1),
            out.stride(-2),
            out.stride(-1),
            ROWS_PER_PROGRAM=rows_per_program,
            BLOCK_SUFFIX=block_suffix,
        )
    return out


def add(A, B, *, alpha=1):
    # Dispatch log per repo convention (asserted by tests via
    # utils.gems_log_prefix): _ascend overrides log GEMS_<VENDOR> <OP>.
    logger.debug("GEMS_ASCEND ADD")
    if (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.device.type == "npu"
        and B.device.type == "npu"
    ):
        if B.device != A.device:
            B = B.to(A.device)
        if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
            if type(alpha) in (int, float) and equal_contiguous(A, B):
                return run_pointwise(A, B, 0, float(alpha))
            return _generic_add(A, B, alpha=alpha)
        hw = _try_hw_add(A, B, alpha)
        if hw is not None:
            return hw
        if type(alpha) in (int, float):
            if equal_contiguous(A, B):
                return run_pointwise(A, B, 0, float(alpha))
            if (
                A.dtype == B.dtype == torch.float32
                and A.shape == B.shape
                and A.ndim >= 2
                and 0 < A.shape[-1] <= 32
                and _collapsed_row_stride(A.shape, A.stride()) is not None
                and _collapsed_row_stride(B.shape, B.stride()) is not None
            ):
                return _launch_suffix_add(A, B, alpha)
    return _generic_add(A, B, alpha=alpha)
