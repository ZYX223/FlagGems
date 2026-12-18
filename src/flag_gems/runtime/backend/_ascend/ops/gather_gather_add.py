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

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle


@libentry()
@triton.jit
def _projected_row_sum(
    Edge, Send, Recv, SI, RI, Out, N: tl.constexpr, GRID: tl.constexpr
):
    col = tl.arange(0, 512)
    for row in range(tle.program_id(0), N, GRID):
        s = tl.load(SI + row).to(tl.int32)
        r = tl.load(RI + row).to(tl.int32)
        edge = tl.load(Edge + row * 512 + col)
        sender = tl.load(Send + s * 512 + col)
        receiver = tl.load(Recv + r * 512 + col)
        tl.store(Out + row * 512 + col, (edge + sender) + receiver)


@lru_cache(maxsize=2)
def _index_bounds(index, version):
    # Static indices recur in both forward and checkpoint replay.
    host = index.cpu()
    return int(host.min()), int(host.max())


class _GatherGatherAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, src, send, dst, recv):
        for index, table in ((send, src), (recv, dst)):
            if index.is_inference():
                lo, hi = _index_bounds.__wrapped__(index, None)
            else:
                lo, hi = _index_bounds(index, index._version)
            if lo < 0 or hi >= table.size(1):
                raise IndexError("gather index out of range")
        out = torch.empty_like(x)
        grid = min(4096, x.size(1))
        with torch_device_fn.device(x.device):
            _projected_row_sum[(grid,)](x, src, dst, send, recv, out, x.size(1), grid)
        ctx.save_for_backward(send, recv)
        ctx.src_shape, ctx.dst_shape = src.shape, dst.shape
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        send, recv = ctx.saved_tensors
        grad = grad.contiguous()
        dst = grad.new_zeros(ctx.dst_shape).index_add_(1, recv, grad)
        src = grad.new_zeros(ctx.src_shape).index_add_(1, send, grad)
        return grad, src, None, dst, None


def gather_gather_add(x, src, send, dst, recv):
    """Fuse two indexed additions for single-batch FP32 rows of width 512."""
    from flag_gems.fused.gather_gather_add import gather_gather_add as common

    if (
        x.numel()
        and all(
            t.ndim == 3
            and t.size(0) == 1
            and t.size(2) == 512
            and t.numel() < 2**31
            and t.dtype == torch.float32
            for t in (x, src, dst)
        )
        and all(
            t.device == x.device and t.is_contiguous() and not t.is_neg()
            for t in (x, src, send, dst, recv)
        )
        and all(
            i.shape == (x.size(1),) and i.dtype in (torch.int32, torch.int64)
            for i in (send, recv)
        )
    ):
        return _GatherGatherAdd.apply(x, src, send, dst, recv)
    return common(x, src, send, dst, recv)
