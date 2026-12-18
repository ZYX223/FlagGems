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
from flag_gems.utils.matmul_precision import round_tf32_rne

from .addmm.kernels import _canonicalize_prerounded_tf32
from .mm import _precision

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _cat_rne_kernel(
    x0,
    x1,
    x2,
    raw,
    rounded,
    batch_size,
    rows,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    S00: tl.constexpr,
    S01: tl.constexpr,
    S02: tl.constexpr,
    S10: tl.constexpr,
    S11: tl.constexpr,
    S12: tl.constexpr,
    S20: tl.constexpr,
    S21: tl.constexpr,
    S22: tl.constexpr,
    BLOCK: tl.constexpr,
):
    part = tl.program_id(1)
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if part == 0:
        x, width, start = x0, W0, 0
        sb, sr, sc = S00, S01, S02
    elif part == 1:
        x, width, start = x1, W1, W0
        sb, sr, sc = S10, S11, S12
    else:
        x, width, start = x2, W2, W0 + W1
        sb, sr, sc = S20, S21, S22
    col = pos % width
    row = (pos // width) % rows
    batch = pos // (width * rows)
    mask = pos < batch_size * rows * width
    offset = batch * sb + row * sr + col * sc
    value = tl.load(x + offset, mask=mask, other=0.0)
    dest = (batch * rows + row) * (W0 + W1 + W2) + start + col
    # Preserve the original bits for backward, including NaN payloads.
    bits = value.to(tl.uint32, bitcast=True)
    tl.store(raw.to(tl.pointer_type(tl.uint32)) + dest, bits, mask=mask)
    tl.store(
        rounded + dest, _canonicalize_prerounded_tf32(round_tf32_rne(value)), mask=mask
    )


def can_cat_rne(xs, dim):
    """Check whether a last-axis concatenation can feed the tiled XF32 path."""
    if len(xs) != 3:
        return False
    first = xs[0]
    if first.ndim not in (2, 3) or dim not in (-1, first.ndim - 1):
        return False
    if first.device.type != "cuda" or any(
        x.shape[:-1] != first.shape[:-1]
        or not x.numel()
        or x.device != first.device
        or x.dtype != torch.float32
        or x.is_neg()
        for x in xs
    ):
        return False
    m = first.numel() // first.size(-1)
    k = sum(x.size(-1) for x in xs)
    # Estimate the tiled AddMM threshold with its smallest supported output width.
    return (
        m >= 512
        and k >= 128
        and k % 32 == 0
        and m * k >= 2**23
        and 4 * (m * k + k * 256) <= 2**31
        and _precision(first, first) == "tf32"
    )


def cat_rne(tensors):
    """Concatenate three FP32 tensors on the last axis and also emit XF32 operands."""
    logger.debug("GEMS_HYGON CAT_RNE")
    x, y, z = tensors
    if x.ndim not in (2, 3) or any(
        t.shape[:-1] != x.shape[:-1]
        or not t.numel()
        or t.device != x.device
        or t.dtype != torch.float32
        or t.is_neg()
        for t in (x, y, z)
    ):
        raise ValueError(
            "cat_rne expects three nonempty FP32 matrices or batches with matching leading dimensions"
        )
    batch = x.size(0) if x.ndim == 3 else 1
    rows = x.size(-2)
    widths = [t.size(-1) for t in (x, y, z)]
    strides = [t.stride() if t.ndim == 3 else (0, *t.stride()) for t in (x, y, z)]
    raw = x.new_empty((*x.shape[:-1], sum(widths)))
    rounded = torch.empty_like(raw)
    grid = (triton.cdiv(batch * rows * max(widths), 1024), 3)
    with torch_device_fn.device(x.device):
        _cat_rne_kernel[grid](
            x,
            y,
            z,
            raw,
            rounded,
            batch,
            rows,
            *widths,
            *strides[0],
            *strides[1],
            *strides[2],
            BLOCK=1024,
            num_warps=4,
        )
    return raw, rounded
