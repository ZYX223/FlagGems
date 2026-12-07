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


"""Experimental Ascend FP32 vector primitives; fresh outputs and no Native math."""

import math
import torch
import triton
import triton.language as tl
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import libentry
from flag_gems.utils.triton_lang_extension import div_rn


def _eligible(x):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.dtype == torch.float32
        and x.layout == torch.strided
        and not x.is_conj()
        and not x.is_neg()
    )


def _grid(n, block, programs):
    cap = 2 * CORE_NUM if programs is None else programs
    return min(triton.cdiv(n, block), max(1, int(cap)))


@libentry()
@triton.jit(do_not_specialize=["alpha"])
def _pointwise(X, Y, O, N, alpha, OP: tl.constexpr, BLOCK: tl.constexpr):
    for base in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        offsets = base.to(tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
        x = tl.load(X + offsets, offsets < N, other=0)
        if OP == 0:
            y = tl.load(Y + offsets, offsets < N, other=0)
            out = x + y * alpha
        elif OP == 1:
            out = tl.fdiv(x, 1.0 + tl.exp(-x))
        else:
            dy = tl.load(Y + offsets, offsets < N, other=0)
            sigma = div_rn(1.0, 1.0 + tl.exp(-x))
            out = dy * sigma * (1.0 + x * (1.0 - sigma))
        tl.store(O + offsets, out, offsets < N)


def _run_pointwise(x, y, kind, alpha, block, programs):
    if not _eligible(x) or not x.is_contiguous():
        raise ValueError("requires contiguous FP32 NPU input")
    if kind in (0, 2) and (
        not _eligible(y)
        or y.device != x.device
        or y.shape != x.shape
        or not y.is_contiguous()
    ):
        raise ValueError("requires equal contiguous FP32 operands")
    if block not in (256, 512, 1024, 2048, 4096):
        raise ValueError("unqualified block size")
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    n = x.numel()
    if n:
        block = min(block, triton.next_power_of_2(n))
    if n:
        with torch_device_fn.device(x.device):
            _pointwise[(_grid(n, block, programs),)](
                x, y, out, n, alpha, kind, block, num_warps=4, multibuffer=False
            )
    return out


def add(a, b, *, alpha=1.0, block=1024, programs=None):
    if not isinstance(alpha, (int, float)):
        raise TypeError("real alpha required")
    return _run_pointwise(a, b, 0, float(alpha), block, programs)


def silu(x, *, block=1024, programs=None):
    return _run_pointwise(x, x, 1, 1.0, block, programs)


def silu_backward(grad, x, *, block=1024, programs=None):
    return _run_pointwise(x, grad, 2, 1.0, block, programs)


@libentry()
@triton.jit
def _slice_interval(
    G, O, N, START: tl.constexpr, COUNT: tl.constexpr, BLOCK: tl.constexpr
):
    for base in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        offsets = base.to(tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
        if COUNT == 0:
            value = tl.full((BLOCK,), 0.0, tl.float32)
        elif COUNT == 1:
            value = tl.where(
                (offsets >= START) & (offsets < START + COUNT), tl.load(G), 0.0
            )
        else:
            if (base + BLOCK <= START) | (base >= START + COUNT):
                value = tl.full((BLOCK,), 0.0, tl.float32)
            elif (base >= START) & (base + BLOCK <= START + COUNT):
                value = tl.load(G + offsets - START)
            else:
                selected = offsets - START
                safe = tl.maximum(0, tl.minimum(selected, COUNT - 1))
                value = tl.load(
                    G + safe,
                    (selected >= 0) & (selected < COUNT) & (offsets < N),
                    other=0.0,
                )
        tl.store(O + offsets, value, offsets < N)


"""Contiguous FP32 layout experiments; reuse the validated cat math with new tiling."""
import math
import torch
import triton
import triton.language as tl
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.ops.cat import _cat_last_dim_multi_kernel
from flag_gems.utils import libentry


def eligible(x):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.dtype == torch.float32
        and x.layout == torch.strided
        and x.is_contiguous()
        and not x.is_conj()
        and not x.is_neg()
    )


@libentry()
@triton.jit
def _copy_contiguous(X, O, N, BLOCK: tl.constexpr):
    for base in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        offsets = base.to(tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
        value = tl.load(X + offsets, offsets < N, other=0.0)
        tl.store(O + offsets, value, offsets < N)


def clone(x, *, block=4096, programs=48):
    if not eligible(x):
        raise ValueError("contiguous ordinary FP32 NPU tensor required")
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    n = x.numel()
    if n:
        block = min(block, triton.next_power_of_2(n))
        grid = min(triton.cdiv(n, block), programs)
        with torch_device_fn.device(x.device):
            _copy_contiguous[(grid,)](x, out, n, block, num_warps=4, multibuffer=False)
    return out


def cat(inputs, dim=-1, *, block_rows=8, block_cols=512, programs=48):
    inputs = tuple(inputs)
    if not 2 <= len(inputs) <= 4 or not all(eligible(x) for x in inputs):
        raise ValueError("2..4 contiguous FP32 NPU inputs required")
    rank = inputs[0].ndim
    if not rank or not -rank <= dim < rank or dim % rank != rank - 1:
        raise ValueError("last-axis cat required")
    prefix = tuple(inputs[0].shape[:-1])
    device = inputs[0].device
    if any(tuple(x.shape[:-1]) != prefix or x.device != device for x in inputs):
        raise ValueError("cat prefix/device mismatch")
    widths = tuple(x.shape[-1] for x in inputs) + (0,) * (4 - len(inputs))
    shape = prefix + (sum(widths),)
    out = torch.empty(shape, device=device, dtype=torch.float32)
    rows = math.prod(prefix)
    if out.numel():
        blocks = triton.cdiv(max(widths), block_cols)
        grid = min(programs, triton.cdiv(rows, block_rows) * blocks)
        pointers = list(inputs) + [inputs[0]] * (4 - len(inputs))
        with torch_device_fn.device(device):
            _cat_last_dim_multi_kernel[(grid,)](
                *pointers,
                out,
                rows,
                widths,
                blocks,
                grid,
                block_rows,
                block_cols,
                num_warps=4,
                multibuffer=False
            )
    return out


"""FP32 last-dimension LayerNorm with a persistent row schedule."""
import math, torch, triton
import triton.language as tl
from flag_gems.utils import libentry
from flag_gems.runtime import torch_device_fn


@libentry()
@triton.jit(do_not_specialize=["eps"])
def _ln(
    X, W, B, Y, Mean, Rstd, M, N: tl.constexpr, eps, BR: tl.constexpr, BN: tl.constexpr
):
    c = tl.arange(0, BN)
    cm = c < N
    if W is not None:
        w = tl.load(W + c, cm, other=1.0)
    else:
        w = 1.0
    if B is not None:
        b = tl.load(B + c, cm, other=0.0)
    else:
        b = 0.0
    for tile in range(tl.program_id(0), tl.cdiv(M, BR), tl.num_programs(0)):
        rows = tile.to(tl.int64) * BR + tl.arange(0, BR).to(tl.int64)
        mask = (rows[:, None] < M) & cm[None, :]
        x = tl.load(X + rows[:, None] * N + c[None, :], mask, other=0.0)
        mean = tl.sum(x, 1) / N
        d = x - mean[:, None]
        variance = tl.sum(tl.where(cm[None, :], d * d, 0.0), 1) / N
        rstd = tl.rsqrt(variance + eps)
        y = d * rstd[:, None] * w + b
        tl.store(Y + rows[:, None] * N + c[None, :], y, mask)
        tl.store(Mean + rows, mean, rows < M)
        tl.store(Rstd + rows, rstd, rows < M)


def native_layer_norm(
    x, normalized_shape, weight=None, bias=None, eps=1e-5, *, block_rows=2, programs=48
):
    if (
        x.device.type != "npu"
        or x.dtype != torch.float32
        or not x.is_contiguous()
        or x.is_conj()
        or x.is_neg()
    ):
        raise ValueError("ordinary contiguous FP32 NPU input required")
    shape = tuple(normalized_shape)
    if (
        len(shape) != 1
        or x.ndim < 1
        or shape[0] != x.shape[-1]
        or not 0 < shape[0] <= 4096
    ):
        raise ValueError("last dimension in1..4096 required")
    for t in [weight, bias]:
        if t is not None and (
            t.device != x.device
            or t.dtype != x.dtype
            or tuple(t.shape) != shape
            or not t.is_contiguous()
            or t.is_conj()
            or t.is_neg()
        ):
            raise ValueError("ordinary contiguous FP32 affine vectors required")
    if block_rows not in (1, 2, 4, 8) or programs < 1:
        raise ValueError("invalid schedule")
    n = shape[0]
    # Bound live vector storage for wider normalized rows.
    block_rows = min(block_rows, max(1, 4096 // triton.next_power_of_2(n)))
    m = x.numel() // n
    stats = x.shape[:-1] + (1,)
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    mean = torch.empty(stats, dtype=x.dtype, device=x.device)
    rstd = torch.empty(stats, dtype=x.dtype, device=x.device)
    if m:
        with torch_device_fn.device(x.device):
            _ln[(min(programs, triton.cdiv(m, block_rows)),)](
                x,
                weight,
                bias,
                y,
                mean,
                rstd,
                m,
                n,
                eps,
                block_rows,
                triton.next_power_of_2(n),
                num_warps=4,
                multibuffer=False,
            )
    return y, mean, rstd


# General dispatch predicates and fixed configurations selected before training.
import os

_CONFIGS = {
    "add-small": [4096, 48],
    "add-large": [4096, 48],
    "silu-large": [4096, 48],
    "silu_backward-large": [4096, 48],
    "slice_backward-large": [4096, 48],
    "cat-small": [16, 512, 65535],
    "cat-large": [16, 512, 48],
    "clone-small": [4096, 48],
    "clone-large": [4096, 48],
    "layer_norm-small": [4, 65535],
    "layer_norm-large": [8, 48],
}
_RETAINED = frozenset(
    ["add", "silu_backward", "clone", "cat", "slice_backward", "layer_norm", "silu"]
)
_ENABLED = frozenset(
    filter(
        None, os.getenv("GRAPHCAST_V13_PATHS", ",".join(sorted(_RETAINED))).split(",")
    )
)
if not _ENABLED <= _RETAINED:
    raise ValueError("Unknown V13 ablation path")
COUNTS = {}


def enabled(name):
    return name in _ENABLED


def mark(name):
    COUNTS[name] = COUNTS.get(name, 0) + 1


def config(name, n):
    return _CONFIGS.get(
        name + ("-small" if n < 1048576 else "-large"), _CONFIGS.get(name + "-large")
    )


def ordinary_contiguous(x):
    return _eligible(x) and x.is_contiguous()


def can_add(a, b, alpha):
    return (
        enabled("add")
        and type(alpha) in (int, float)
        and ordinary_contiguous(a)
        and ordinary_contiguous(b)
        and a.shape == b.shape
        and a.device == b.device
    )


def optimized_add(a, b, alpha):
    block, programs = config("add", a.numel())
    mark("add")
    return add(a, b, alpha=alpha, block=block, programs=programs)


def can_silu_backward(g, x):
    return (
        enabled("silu_backward")
        and ordinary_contiguous(x)
        and ordinary_contiguous(g)
        and x.shape == g.shape
        and x.device == g.device
    )


def optimized_silu_backward(g, x):
    block, programs = config("silu_backward", x.numel())
    mark("silu_backward")
    return silu_backward(g, x, block=block, programs=programs)


def can_clone(x, memory_format):
    return (
        enabled("clone")
        and ordinary_contiguous(x)
        and memory_format in (None, torch.preserve_format, torch.contiguous_format)
    )


def optimized_clone(x):
    block, programs = config("clone", x.numel())
    mark("clone")
    return clone(x, block=block, programs=programs)


def try_cat(xs, dim):
    if not enabled("cat") or not 2 <= len(xs) <= 4:
        return None
    n = sum(x.numel() for x in xs)
    if not ((n >= 1048576 and max(x.shape[-1] for x in xs) <= 128) or n >= 268435456):
        return None
    if not all(ordinary_contiguous(x) for x in xs):
        return None
    first = xs[0]
    if (
        first.ndim < 1
        or not -first.ndim <= dim < first.ndim
        or dim % first.ndim != first.ndim - 1
    ):
        return None
    if any(x.shape[:-1] != first.shape[:-1] or x.device != first.device for x in xs):
        return None
    br, bc, programs = config("cat", n)
    mark("cat")
    return cat(xs, dim, block_rows=br, block_cols=bc, programs=programs)


def can_ln(x, shape, weight, bias):
    if (
        not enabled("layer_norm")
        or x.numel() < 16777216
        or not ordinary_contiguous(x)
        or x.ndim < 1
        or tuple(shape) != (x.shape[-1],)
        or not (256 <= x.shape[-1] <= 1024 and (x.shape[-1] & (x.shape[-1] - 1)) == 0)
    ):
        return False
    return all(
        t is None
        or (
            ordinary_contiguous(t)
            and t.device == x.device
            and tuple(t.shape) == tuple(shape)
        )
        for t in (weight, bias)
    )


def optimized_ln(x, shape, weight, bias, eps):
    br, programs = config("layer_norm", x.numel())
    mark("layer_norm")
    return native_layer_norm(
        x, shape, weight, bias, eps, block_rows=br, programs=programs
    )


def can_prefix_slice(grad, sizes, dim, start, end, step):
    if (
        not enabled("slice_backward")
        or not ordinary_contiguous(grad)
        or not 1 <= len(sizes) <= 4
        or len(sizes) != grad.ndim
        or step != 1
        or not -len(sizes) <= dim < len(sizes)
        or any(n < 0 for n in sizes)
    ):
        return False
    dim %= len(sizes)
    start, stop, step = slice(start, end, step).indices(sizes[dim])
    expected = list(sizes)
    expected[dim] = max(stop - start, 0)
    return (
        start == 0
        and math.prod(sizes[:dim]) == 1
        and tuple(expected) == tuple(grad.shape)
    )


def optimized_prefix_slice(grad, sizes):
    n = math.prod(sizes)
    out = torch.empty(sizes, dtype=grad.dtype, device=grad.device)
    mark("slice_backward")
    if n:
        block = min(1024, triton.next_power_of_2(n))
        grid = _grid(n, block, 48)
        with torch_device_fn.device(grad.device):
            _slice_interval[(grid,)](
                grad, out, n, 0, grad.numel(), block, num_warps=4, multibuffer=False
            )
    return out


def can_silu(x):
    return enabled("silu") and x.numel() <= 8388608 and ordinary_contiguous(x)


def optimized_silu(x):
    block, programs = config("silu", x.numel())
    mark("silu")
    return silu(x, block=block, programs=programs)
