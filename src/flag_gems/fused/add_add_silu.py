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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext


@libentry()
@triton.jit
def _add_add_silu_kernel(X, A, B, Out, n, BLOCK: tl.constexpr, FAST_DIV: tl.constexpr):
    offsets = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    value = tl.load(X + offsets, mask, other=0.0)
    value = value + tl.load(A + offsets, mask, other=0.0)
    value = value + tl.load(B + offsets, mask, other=0.0)
    denominator = 1.0 + tl.exp(-value)
    if FAST_DIV:
        result = tl.fdiv(value, denominator)
    else:
        result = value / denominator
    tl.store(Out + offsets, result, mask)


def _run(addend, residual_a, residual_b, *, block, fast_div):
    inputs = (addend, residual_a, residual_b)
    if any(x.device != addend.device for x in inputs):
        raise ValueError("add_add_silu requires inputs on the same device")
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        raise RuntimeError("add_add_silu is inference-only")
    if not all(
        x.dtype == torch.float32
        and x.shape == addend.shape
        and x.is_contiguous()
        and not x.is_neg()
        for x in inputs
    ):
        from flag_gems import add, silu

        # Direct FlagGems calls bypass ATen negative-view dispatch.
        x, a, b = (t.resolve_neg() for t in inputs)
        return silu(add(add(x, a), b))

    out = torch.empty_like(addend)
    n = addend.numel()
    if n:
        with torch_device_fn.device(addend.device):
            _add_add_silu_kernel[(triton.cdiv(n, block),)](
                *inputs, out, n, BLOCK=block, FAST_DIV=fast_div
            )
    return out


def add_add_silu(addend, residual_a, residual_b):
    """Compute SiLU((addend + residual_a) + residual_b) for inference."""
    return _run(addend, residual_a, residual_b, block=1024, fast_div=True)
