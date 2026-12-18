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

"""FP32 row-broadcast kernels with positive input pitch and fresh outputs."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.triton_lang_extension import div_rn


def _eligible(x, coefficient):
    if not (type(x) is torch.Tensor and type(coefficient) is torch.Tensor):
        return False
    if not (
        x.device.type == "npu"
        and x.device == coefficient.device
        and x.dtype == coefficient.dtype == torch.float32
        and x.layout == coefficient.layout == torch.strided
        and not x.is_conj()
        and not coefficient.is_conj()
        and not x.is_neg()
        and not coefficient.is_neg()
    ):
        return False
    if x.ndim not in (2, 3) or (x.ndim == 3 and x.shape[0] != 1):
        return False
    rows, cols = x.shape[-2:]
    if not (
        1 <= cols <= 128
        and x.numel() >= 4096
        and x.stride(-1) == 1
        and x.stride(-2) >= cols
    ):
        return False
    if coefficient.ndim > x.ndim or not coefficient.is_contiguous():
        return False
    if coefficient.numel() == 1:
        return all(n == 1 for n in coefficient.shape)
    return (
        coefficient.numel() == cols
        and coefficient.shape[-1] == cols
        and all(n == 1 for n in coefficient.shape[:-1])
    )


@libentry()
@triton.jit
def _row_broadcast_tiled(
    X,
    B,
    OUT,
    ROWS,
    COLS: tl.constexpr,
    PITCH: tl.constexpr,
    SCALAR: tl.constexpr,
    DIVIDE: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    c = tl.arange(0, BC)
    if SCALAR:
        b = tl.load(B)
    else:
        b = tl.load(B + c, c < COLS, other=1)[None, :]
    for base in range(tl.program_id(0) * BR, ROWS, tl.num_programs(0) * BR):
        rr = base.to(tl.int64) + tl.arange(0, BR).to(tl.int64)
        mask = (rr[:, None] < ROWS) & (c[None, :] < COLS)
        x = tl.load(X + rr[:, None] * PITCH + c[None, :], mask, other=0)
        if DIVIDE:
            y = div_rn(x, b)
        else:
            y = x * b
        tl.store(OUT + rr[:, None] * COLS + c[None, :], y, mask)


@libentry()
@triton.jit
def _row_broadcast_flat(
    X,
    B,
    OUT,
    N,
    COLS: tl.constexpr,
    PITCH: tl.constexpr,
    SCALAR: tl.constexpr,
    DIVIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if SCALAR:
        scalar = tl.load(B)
    for base in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        offsets = base.to(tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
        if PITCH == COLS:
            x = tl.load(X + offsets, offsets < N, other=0)
        else:
            x = tl.load(
                X + (offsets // COLS) * PITCH + offsets % COLS, offsets < N, other=0
            )
        if SCALAR:
            b = scalar
        else:
            b = tl.load(B + offsets % COLS, offsets < N, other=1)
        if DIVIDE:
            y = div_rn(x, b)
        else:
            y = x * b
        tl.store(OUT + offsets, y, offsets < N)


@libentry()
@triton.jit
def _prepare_broadcast_period(
    B, T, COLS: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr
):
    rr = tl.arange(0, BR)
    cc = tl.arange(0, BC)
    b = tl.load(B + cc, cc < COLS, other=1)
    tl.store(
        T + rr[:, None] * COLS + cc[None, :],
        tl.broadcast_to(b[None, :], (BR, BC)),
        cc[None, :] < COLS,
    )


@libentry()
@triton.jit
def _periodic_broadcast(
    X, T, OUT, N, SEGMENT: tl.constexpr, BLOCK: tl.constexpr, DIVIDE: tl.constexpr
):
    offsets = tl.arange(0, BLOCK)
    b = tl.load(T + offsets, offsets < SEGMENT, other=1)
    for base in range(tl.program_id(0) * SEGMENT, N, tl.num_programs(0) * SEGMENT):
        ix = base.to(tl.int64) + offsets.to(tl.int64)
        mask = (offsets < SEGMENT) & (ix < N)
        x = tl.load(X + ix, mask, other=0)
        if DIVIDE:
            y = div_rn(x, b)
        else:
            y = x * b
        tl.store(OUT + ix, y, mask)


def _run_periodic(x, coefficient, divide):
    block = 4096
    cols = x.shape[-1]
    bc = triton.next_power_of_2(cols)
    br = block // bc
    segment = br * cols
    # Only this invocation's coefficients are used; no tensor values are cached.
    temp = torch.empty(segment, device=x.device, dtype=x.dtype)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    with torch_device_fn.device(x.device):
        _prepare_broadcast_period[(1,)](
            coefficient, temp, cols, br, bc, num_warps=4, multibuffer=False
        )
        grid = min(triton.cdiv(x.numel(), segment), 48)
        _periodic_broadcast[(grid,)](
            x,
            temp,
            out,
            x.numel(),
            segment,
            block,
            divide,
            num_warps=4,
            multibuffer=False,
        )
    return out


def _run(x, coefficient, divide, block):
    rows, cols = x.shape[-2:]
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    with torch_device_fn.device(x.device):
        if cols == 1:
            grid = min(triton.cdiv(x.numel(), block), 48)
            _row_broadcast_flat[(grid,)](
                x,
                coefficient,
                out,
                x.numel(),
                cols,
                x.stride(-2),
                coefficient.numel() == 1,
                divide,
                block,
                num_warps=4,
                multibuffer=False,
            )
        else:
            bc = triton.next_power_of_2(cols)
            br = min(256, max(1, block // bc))
            grid = min(triton.cdiv(rows, br), 48)
            _row_broadcast_tiled[(grid,)](
                x,
                coefficient,
                out,
                rows,
                cols,
                x.stride(-2),
                coefficient.numel() == 1,
                divide,
                br,
                bc,
                num_warps=4,
                multibuffer=False,
            )
    return out


def try_binary(a, b, *, divide=False):
    if not _eligible(a, b):
        if divide or not _eligible(b, a):
            return None
        a, b = b, a
    cols = a.shape[-1]
    if (
        a.is_contiguous()
        and 2 <= cols <= 32
        and cols & (cols - 1)
        and a.numel() >= 4194304
        and b.numel() == cols
    ):
        return _run_periodic(a, b, divide)
    block = (2048 if a.stride(-2) > 1 else 1024) if a.shape[-1] == 1 else 4096
    return _run(a, b, divide, block)
