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

from ..ops.addmm import _project_tf32
from ..ops.gemm_common import round_tf32_rne
from ..ops.index_add import _assert_index_in_bounds, _trusted_index_entry
from .add_add_silu_addmm import add_add_silu_addmm
from .silu_addmm import _eligible

logger = logging.getLogger(__name__)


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
