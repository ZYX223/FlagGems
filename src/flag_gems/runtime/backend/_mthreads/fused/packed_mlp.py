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

from flag_gems.ops.add import add
from flag_gems.ops.silu import silu
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..ops.addmm import _can_project_tf32, _project_tf32, addmm
from ..ops.gemm_common import round_tf32_rne
from ..ops.index_add import _assert_index_in_bounds, _trusted_index_entry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _silu_to_tf32_kernel(
    input,
    output,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    value = tl.load(input + offsets, mask=mask, other=0.0).to(tl.float32)
    activated = tl.fdiv(value, 1.0 + tl.exp(-value))
    packed = round_tf32_rne(activated)
    tl.store(output + offsets, packed, mask=mask)


@libentry()
@triton.jit
def _add_add_silu_to_tf32_kernel(
    addend,
    residual_a,
    residual_b,
    output,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    value = tl.load(addend + offsets, mask=mask, other=0.0)
    value = value + tl.load(residual_a + offsets, mask=mask, other=0.0)
    value = value + tl.load(residual_b + offsets, mask=mask, other=0.0)
    value = value.to(tl.float32)
    activated = tl.fdiv(value, 1.0 + tl.exp(-value))
    packed = round_tf32_rne(activated)
    tl.store(output + offsets, packed, mask=mask)


@triton.jit
def _gather_add_silu_tf32_kernel(
    X,
    Src,
    Dst,
    Send,
    Recv,
    Out,
    M,
    WIDTH: tl.constexpr,
    R: tl.constexpr,
    TAIL: tl.constexpr,
):
    i = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, WIDTH)
    mask = i < M if TAIL else None
    s = tl.load(Send + i, mask=mask, other=0 if TAIL else None).to(tl.int64)
    t = tl.load(Recv + i, mask=mask, other=0 if TAIL else None).to(tl.int64)
    rows = i[:, None] * WIDTH + j[None, :]
    x = tl.load(
        X + rows, mask=(i[:, None] < M if TAIL else None), other=0.0 if TAIL else None
    )
    x = x + tl.load(Src + s[:, None] * WIDTH + j[None, :])
    x = x + tl.load(Dst + t[:, None] * WIDTH + j[None, :])
    act = tl.fdiv(x, 1.0 + tl.exp(-x))
    tl.store(Out + rows, round_tf32_rne(act), mask=(i[:, None] < M if TAIL else None))


@triton.jit
def _lanes4(a, size: tl.constexpr):
    even, odd = tl.split(tl.reshape(a, (size, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return x0, x1, x2, x3


@triton.jit
def _addmm_silu_tf32_kernel(
    X,
    W,
    Bias,
    Out,
    M,
    WIDTH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    p = tl.program_id(0)
    i = p // (WIDTH // BN) * BM + tl.arange(0, BM)
    j = p % (WIDTH // BN) * BN + tl.arange(0, BN)
    f = tl.arange(0, 4)
    xs = _lanes4(tl.load(X + i[:, None] * 4 + f[None, :], i[:, None] < M, 0.0), BM)
    ws = _lanes4(tl.load(W + j[:, None] * 4 + f[None, :]), BN)
    # Keep the four terms in the FP32 K=4 projection's original order.
    z = xs[0][:, None] * ws[0][None, :]
    for a in tl.static_range(1, 4):
        z += xs[a][:, None] * ws[a][None, :]
    z += tl.load(Bias + j)[None, :]
    z = tl.fdiv(z, 1.0 + tl.exp(-z))
    tl.store(
        Out + i[:, None] * WIDTH + j[None, :], round_tf32_rne(z), mask=i[:, None] < M
    )


def _eligible(x, bias, mat2, *inputs, beta=1, alpha=1):
    return (
        x.ndim == mat2.ndim == 2
        and x.size(1) == mat2.size(0)
        and x.is_contiguous()
        and all(
            t.device == x.device and t.dtype == x.dtype and t.is_contiguous()
            for t in inputs
        )
        and _can_project_tf32(
            bias,
            x,
            mat2,
            None,
            torch.is_grad_enabled()
            and any(t.requires_grad for t in (x, bias, mat2, *inputs)),
            beta,
            alpha,
        )
    )


def _activate(x, residuals=()):
    activation = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 1024),)
    kernel = _add_add_silu_to_tf32_kernel if residuals else _silu_to_tf32_kernel
    with torch_device_fn.device(x.device):
        kernel[grid](x, *residuals, activation, x.numel(), BLOCK_SIZE=1024)
    return activation


def silu_addmm(input, bias, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_MTHREADS SILU_ADDMM")
    if _eligible(input, bias, mat2, beta=beta, alpha=alpha):
        return _project_tf32(_activate(input), mat2, bias)
    return addmm(bias, silu(input), mat2, beta=beta, alpha=alpha)


def add_add_silu_addmm(addend, residual_a, residual_b, bias, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_MTHREADS ADD_ADD_SILU_ADDMM")
    if addend.shape == residual_a.shape == residual_b.shape and _eligible(
        addend, bias, mat2, residual_a, residual_b, beta=beta, alpha=alpha
    ):
        return _project_tf32(_activate(addend, (residual_a, residual_b)), mat2, bias)
    return silu_addmm(
        add(add(addend, residual_a), residual_b), bias, mat2, beta=beta, alpha=alpha
    )


def addmm_silu_addmm(bias, mat1, mat2, out_bias, weight):
    """Fuse a four-column projection and SiLU into the next TF32 input."""
    logger.debug("GEMS_MTHREADS ADDMM_SILU_ADDMM")
    m = mat1.size(0)
    if (
        mat1.shape == (m, 4)
        and mat2.shape == (4, 512)
        and bias.shape == (512,)
        and weight.shape == (512, 512)
        and mat2.T.is_contiguous()
        and m >= 4096
    ):
        activation = mat1.new_empty((m, 512))
        if _eligible(activation, out_bias, weight, mat1, mat2.T, bias):
            with torch_device_fn.device(mat1.device):
                _addmm_silu_tf32_kernel[(triton.cdiv(m, 32) * 4,)](
                    mat1, mat2.T, bias, activation, m, 512, 32, 128, num_warps=8
                )
            return _project_tf32(activation, weight, out_bias)
    return silu_addmm(addmm(bias, mat1, mat2), out_bias, weight)


def gather_gather_add_silu_addmm(x, src, send, dst, recv, bias, mat2):
    """Gather two row sets, add them in order and project SiLU in TF32."""
    logger.debug("GEMS_MTHREADS GATHER_GATHER_ADD_SILU_ADDMM")
    if (
        x.ndim == src.ndim == dst.ndim == 2
        and x.size(1) == src.size(1) == dst.size(1) == 512
        and all(
            i.shape == (x.size(0),)
            and i.device == x.device
            and i.dtype in (torch.int32, torch.int64)
            for i in (send, recv)
        )
        and _eligible(x, bias, mat2, src, dst)
    ):
        m, n = x.shape
        with torch_device_fn.device(x.device):
            for index, bound in ((send, src.size(0)), (recv, dst.size(0))):
                if _trusted_index_entry(index, bound) is None:
                    _assert_index_in_bounds(index, bound)
            activation = torch.empty_like(x)
            _gather_add_silu_tf32_kernel[(triton.cdiv(m, 4),)](
                x,
                src,
                dst,
                send.contiguous(),
                recv.contiguous(),
                activation,
                m,
                n,
                4,
                m % 4 != 0,
                num_warps=8,
            )
        return _project_tf32(activation, mat2, bias)
    return add_add_silu_addmm(
        x, src.index_select(0, send), dst.index_select(0, recv), bias, mat2
    )


__all__ = [
    "add_add_silu_addmm",
    "silu_addmm",
    "addmm_silu_addmm",
    "gather_gather_add_silu_addmm",
]
