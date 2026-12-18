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


@triton.jit
def _gather_add_kernel(E, S, T, Send, Recv, Y, N, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 512)[None, :]
    valid = rows < N
    src = tl.load(Send + rows, valid, other=0).to(tl.int32)
    dst = tl.load(Recv + rows, valid, other=0).to(tl.int32)
    off = rows[:, None] * 512 + col
    e = tl.load(E + off, valid[:, None], other=0.0)
    a = tl.load(S + src[:, None] * 512 + col)
    b = tl.load(T + dst[:, None] * 512 + col)
    tl.store(Y + off, (e + a) + b, valid[:, None])


@lru_cache(maxsize=2)
def _index_bounds(index, version):
    # Send and receive indices are reused across all layers and replays.
    host = index.cpu()
    return int(host.min()), int(host.max())


def _bounds(index):
    if index.is_inference():
        return _index_bounds.__wrapped__(index, None)
    return _index_bounds(index, index._version)


class _GatherGatherAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, src, send, dst, recv, bounds):
        for index, table in ((send, src), (recv, dst)):
            lo, hi = bounds(index)
            if lo < 0 or hi >= table.size(1):
                raise IndexError("gather index out of range")
        out = torch.empty_like(x)
        n = x.size(1)
        with torch_device_fn.device(x.device):
            _gather_add_kernel[(triton.cdiv(n, 4),)](
                x, src, dst, send, recv, out, n, ROWS=4, num_warps=4
            )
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
        return grad, src, None, dst, None, None


def _gather_gather_add(x, src, send, dst, recv, bounds):
    if (
        x.device.type in ("cuda", "musa")
        and all(
            t.ndim == 3
            and t.size(0) == 1
            and t.size(2) == 512
            and 0 < t.numel() < 2**31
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
        return _GatherGatherAdd.apply(x, src, send, dst, recv, bounds)
    return (x + src.index_select(1, send)) + dst.index_select(1, recv)


def gather_gather_add(x, src, send, dst, recv):
    """Add rows from two batched feature tables, gathering both along dim 1."""
    return _gather_gather_add(x, src, send, dst, recv, _bounds)
